"""Controlled training, validation selection and a separate frozen test stage.

Full and demonstration results must live in separate output directories. The
demonstration mode is a reduced data/epoch run, not coursework evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision

from .model import PlantClassifier, WEIGHTS_ID, choose_device, image_transform, read_rgb, seed_everything


PIPELINE_VERSION = "1"
CONFIGURATIONS = [
    {"name": "frozen", "fine_tune": False, "class_weighting": False, "augmentation": False},
    {"name": "finetune", "fine_tune": True, "class_weighting": False, "augmentation": False},
    {"name": "weighted", "fine_tune": True, "class_weighting": True, "augmentation": False},
    {"name": "augmented", "fine_tune": True, "class_weighting": False, "augmentation": True},
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def implementation_provenance() -> dict:
    """Reject stale runs/caches after changing code or the tensor libraries."""
    module_dir = Path(__file__).resolve().parent
    return {"source_sha256": {name: sha256_file(module_dir / name)
                              for name in ("model.py", "experiment.py")},
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_manifest(path: str | Path) -> tuple[list[dict], list[str]]:
    with open(path, newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError("The manifest is empty")
    mapping = {}
    for row in records:
        row["class_id"] = int(row["class_id"])
        if row["partition"] not in {"train", "val", "test"}:
            raise ValueError(f"Unexpected partition: {row['partition']}")
        old = mapping.setdefault(row["class_id"], row["class_name"])
        if old != row["class_name"]:
            raise ValueError("Inconsistent class identifiers")
    if sorted(mapping) != list(range(len(mapping))):
        raise ValueError("Class identifiers must be consecutive from zero")
    return records, [mapping[i] for i in range(len(mapping))]


def classification_metrics(y_true, y_pred, class_names: list[str]) -> dict:
    """Macro-F1 uses all fixed classes; undefined per-class values equal zero.

    Balanced accuracy is mean recall among classes with evaluation support.
    Also return fixed-class macro recall and list unsupported classes explicitly.
    """
    truth, prediction = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    k = len(class_names)
    if not k or truth.ndim != 1 or truth.shape != prediction.shape or not truth.size:
        raise ValueError("Expected nonempty equally sized label vectors and class names")
    if (truth < 0).any() or (truth >= k).any() or (prediction < 0).any() or (prediction >= k).any():
        raise ValueError("Labels are outside the fixed class order")
    confusion = np.bincount(k * truth + prediction, minlength=k*k).reshape(k, k)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(k), where=(support + predicted) > 0)
    return {
        "n": int(truth.size), "macro_f1": float(f1.mean()),
        "accuracy": float(tp.sum() / truth.size),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "fixed_class_macro_recall": float(recall.mean()),
        "unsupported_class_ids": np.flatnonzero(support == 0).tolist(),
        "confusion_matrix": confusion.tolist(),
        "per_class": [{"class_id": i, "class_name": name,
                       "precision": float(precision[i]), "recall": float(recall[i]),
                       "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(class_names)],
        "metric_policy": "macro-F1: all fixed classes, undefined=0; balanced accuracy: supported classes only",
    }


def training_class_weights(labels, num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError("Every fixed class must occur in training")
    weights = 1 / np.sqrt(counts.astype(float))
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def select_epoch(history: list[dict]) -> dict:
    if not history:
        raise ValueError("No validation history")
    # max preserves the first occurrence of a tied score.
    return max(history, key=lambda row: row["val_macro_f1"])


class ImageDataset(Dataset):
    def __init__(self, records: list[dict], image_root: str | Path,
                 image_size: int = 224, augmentation: bool = False):
        self.records, self.image_root = records, Path(image_root)
        self.transform = image_transform(image_size, augmentation)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return self.transform(read_rgb(self.image_root / row["path"])), row["class_id"]


def _subset(records: list[dict], partition: str, mode: str) -> list[dict]:
    selected = [r for r in records if r["partition"] == partition]
    if mode == "demo":
        limit = 4 if partition == "train" else 2
        counts, limited = {}, []
        for row in selected:
            label = row["class_id"]
            if counts.get(label, 0) < limit:
                limited.append(row)
                counts[label] = counts.get(label, 0) + 1
        selected = limited
    if not selected:
        raise ValueError(f"Empty {partition} partition")
    return selected


def _loader(dataset, batch_size, shuffle=False, seed=42, num_workers=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=generator,
                      persistent_workers=num_workers > 0)


def _device_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _predict(model, loader, device, features=False):
    model.eval()
    logits, truths = [], []
    with torch.inference_mode():
        for x, y in loader:
            scores = model.classify_features(x.to(device)) if features else model(x.to(device))
            logits.append(scores.cpu())
            truths.append(y)
    return torch.cat(truths).numpy(), torch.cat(logits).numpy()


def _cache_features(model, records, image_root, cache_dir, key, device,
                    image_size, batch_size, num_workers):
    """Lossless float32 cache of stages 1-3, frozen identically in every model."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.pt"
    identifiers = [r["image_id"] for r in records]
    if path.exists():
        cached = torch.load(path, weights_only=True, map_location="cpu")
        if cached["image_ids"] != identifiers:
            raise ValueError("Feature-cache manifest order mismatch")
        return TensorDataset(cached["features"], cached["labels"])
    model.eval()
    source = _loader(ImageDataset(records, image_root, image_size), batch_size,
                     num_workers=num_workers)
    features, labels = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for x, y in source:
            features.append(model.encode(x.to(device)).cpu())
            labels.append(y)
    cached = {"features": torch.cat(features), "labels": torch.cat(labels),
              "image_ids": identifiers}
    tmp = path.with_suffix(".tmp")
    torch.save(cached, tmp)
    tmp.replace(path)
    print(f"Cached {len(records)} images in {time.perf_counter()-started:.1f}s", flush=True)
    return TensorDataset(cached["features"], cached["labels"])


def _export_predictions(directory, prefix, records, logits, class_names):
    logits_tensor = torch.as_tensor(logits)
    probabilities = logits_tensor.softmax(dim=1).numpy()
    predictions = probabilities.argmax(axis=1)
    truth = [r["class_id"] for r in records]
    metrics = classification_metrics(truth, predictions, class_names)
    write_json(Path(directory) / f"{prefix}_metrics.json", metrics)
    with open(Path(directory) / f"{prefix}_per_class.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics["per_class"][0]))
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    with open(Path(directory) / f"{prefix}_predictions.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "path", "true_class_id", "true_class_name",
                                                   "predicted_class_id", "predicted_class_name", "confidence", "correct"])
        writer.writeheader()
        for i, row in enumerate(records):
            pred = int(predictions[i])
            writer.writerow({"image_id": row["image_id"], "path": row["path"],
                             "true_class_id": row["class_id"], "true_class_name": row["class_name"],
                             "predicted_class_id": pred, "predicted_class_name": class_names[pred],
                             "confidence": float(probabilities[i, pred]), "correct": int(pred == row["class_id"])})
    np.savez_compressed(Path(directory) / f"{prefix}_logits.npz", logits=np.asarray(logits),
                        labels=np.asarray(truth), image_ids=np.asarray([r["image_id"] for r in records]))
    return metrics


def _environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "numpy": str(np.__version__),
            "device": str(device), "cuda": str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
            "determinism": "fixed seeds; deterministic algorithms requested with warn_only=True; cross-device identity not guaranteed"}


def run_training(manifest_csv: str | Path, image_root: str | Path,
                 output_dir: str | Path, checkpoint_dir: str | Path | None = None,
                 *, mode: str = "full", epochs: int = 8, batch_size: int = 32,
                 device: str = "auto", num_workers: int = 0, seed: int = 42,
                 image_size: int = 224, cache_features: bool = True,
                 cache_dir: str | Path | None = None) -> dict:
    """Train all planned models and freeze the validation-selected configuration.

    No test image is decoded here. A full run evaluates all examples; demo uses
    <=4 training and <=2 validation examples per class with one epoch per model.
    Completed runs resume only when protocol and checkpoint hashes agree.
    """
    if mode not in {"full", "demo"}:
        raise ValueError("mode must be full or demo")
    if epochs < 1 or batch_size < 2:
        raise ValueError("Positive epochs and batch_size >= 2 required")
    epochs = 1 if mode == "demo" else epochs
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir else output_dir / ".feature_cache"
    target = choose_device(device)
    records, class_names = read_manifest(manifest_csv)
    train_rows, val_rows = _subset(records, "train", mode), _subset(records, "val", mode)
    manifest_hash = sha256_file(manifest_csv)
    protocol = {"pipeline_version": PIPELINE_VERSION, "manifest_sha256": manifest_hash,
                "implementation": implementation_provenance(),
                "mode": mode, "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "image_size": image_size, "pretrained_weights": WEIGHTS_ID,
                "head_lr": 1e-3, "stage4_lr": 1e-4, "weight_decay": 1e-4,
                "optimizer": "AdamW", "configurations": CONFIGURATIONS,
                "checkpoint_selection": "maximum validation macro-F1; earliest epoch wins ties",
                "configuration_selection": "maximum validation macro-F1; predefined configuration order wins ties",
                "class_names": class_names, "train_n": len(train_rows), "val_n": len(val_rows),
                "cache_features": cache_features, "transform": "full-frame 224 resize (or image_size), ImageNet normalisation; no crops"}
    protocol_path = output_dir / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output directory contains a different frozen protocol; use a new directory")
    write_json(protocol_path, protocol)
    protocol_hash = sha256_file(protocol_path)
    selection_path = output_dir / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection["protocol_sha256"] != protocol_hash:
            raise ValueError("Selection protocol mismatch")
        for name, value in selection["models"].items():
            if sha256_file(checkpoint_dir / f"{name}.pt") != value["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {name}")
        return selection
    if (output_dir / "test_summary.json").exists():
        raise ValueError("Cannot train after test evaluation in this output directory")
    write_json(output_dir / "environment.json", _environment(target))
    weights = training_class_weights([r["class_id"] for r in train_rows], len(class_names))
    counts = np.bincount([r["class_id"] for r in train_rows], minlength=len(class_names))
    write_json(output_dir / "training_counts.json", {"counts": counts.tolist(),
               "weights": weights.tolist(), "majority_class_id": int(counts.argmax()),
               "formula": "inverse sqrt(training count), divided by mean weight"})
    completed = {}
    implementation_hash = hashlib.sha256(json.dumps(protocol["implementation"], sort_keys=True).encode()).hexdigest()[:16]
    cache_key = f"{manifest_hash[:16]}-{implementation_hash}-{mode}-{image_size}-{PIPELINE_VERSION}-{str(target)}"
    cached_train = cached_val = None
    for config in CONFIGURATIONS:
        name = config["name"]
        folder = output_dir / name
        folder.mkdir(exist_ok=True)
        ckpt_path = checkpoint_dir / f"{name}.pt"
        result_path = folder / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["protocol_sha256"] != protocol_hash or sha256_file(ckpt_path) != result["checkpoint_sha256"]:
                raise ValueError(f"Resume validation failed for {name}")
            completed[name] = result
            continue
        seed_everything(seed)
        model = PlantClassifier(len(class_names), config["fine_tune"], pretrained=True).to(target)
        cache_started = time.perf_counter()
        if cache_features:
            if cached_val is None:
                cached_val = _cache_features(model, val_rows, image_root, cache_dir,
                    cache_key + "-val", target, image_size, batch_size, num_workers)
            if not config["augmentation"] and cached_train is None:
                cached_train = _cache_features(model, train_rows, image_root, cache_dir,
                    cache_key + "-train", target, image_size, batch_size, num_workers)
        cache_seconds = time.perf_counter() - cache_started
        train_is_features = cache_features and not config["augmentation"]
        train_data = cached_train if train_is_features else ImageDataset(train_rows, image_root, image_size, config["augmentation"])
        val_data = cached_val if cache_features else ImageDataset(val_rows, image_root, image_size)
        # Reset after construction/cache, ensuring matching shuffle and RNG sequences.
        seed_everything(seed)
        train_loader = _loader(train_data, batch_size, True, seed, num_workers if not train_is_features else 0)
        val_loader = _loader(val_data, batch_size, num_workers=0 if cache_features else num_workers)
        groups = [{"params": model.backbone.fc.parameters(), "lr": 1e-3}]
        if config["fine_tune"]:
            groups.append({"params": model.backbone.layer4.parameters(), "lr": 1e-4})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(weight=weights.to(target) if config["class_weighting"] else None)
        history, best = [], -1.0
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_started = time.perf_counter()
            total_loss, total_correct, total_n = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(target), y.to(target)
                optimizer.zero_grad(set_to_none=True)
                logits = model.classify_features(x) if train_is_features else model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(y)
                total_correct += int((logits.argmax(1) == y).sum().detach().cpu())
                total_n += len(y)
            truth, logits = _predict(model, val_loader, target, features=cache_features)
            metrics = classification_metrics(truth, logits.argmax(1), class_names)
            val_loss = float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(truth)))
            _device_sync(target)
            row = {"epoch": epoch, "train_loss": total_loss / total_n,
                   "train_accuracy": total_correct / total_n, "val_loss": val_loss,
                   "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
                   "val_balanced_accuracy": metrics["balanced_accuracy"],
                   "seconds": time.perf_counter() - epoch_started}
            history.append(row)
            write_json(folder / "history.json", history)
            print(f"{name} epoch {epoch}/{epochs}: train loss {row['train_loss']:.4f}; val macro-F1 {row['val_macro_f1']:.4f}; {row['seconds']:.1f}s", flush=True)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                              "class_names": class_names, "config": config, "epoch": epoch,
                              "seed": seed, "image_size": image_size, "protocol_sha256": protocol_hash,
                              "manifest_sha256": manifest_hash, "pretrained_weights": WEIGHTS_ID,
                              "val_macro_f1": best}
                temporary = ckpt_path.with_suffix(".tmp")
                torch.save(checkpoint, temporary)
                temporary.replace(ckpt_path)
        training_seconds = time.perf_counter() - started
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        truth, logits = _predict(model, val_loader, target, features=cache_features)
        val_metrics = _export_predictions(folder, "val", val_rows, logits, class_names)
        result = {"name": name, "config": config, "mode": mode, "protocol_sha256": protocol_hash,
                  "checkpoint_sha256": sha256_file(ckpt_path), "best_epoch": checkpoint["epoch"],
                  "validation": val_metrics, "training_seconds": training_seconds,
                  "cache_seconds": cache_seconds, "history": history,
                  "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "total_parameters": sum(p.numel() for p in model.parameters())}
        write_json(result_path, result)
        completed[name] = result
        del model, optimizer
        if target.type == "mps":
            torch.mps.empty_cache()
    selected = max(completed, key=lambda name: completed[name]["validation"]["macro_f1"])
    selection = {"selected_model": selected, "mode": mode, "protocol_sha256": protocol_hash,
                 "manifest_sha256": manifest_hash, "models": completed,
                 "selection_basis": "validation macro-F1 only; no test predictions used",
                 "test_evaluated": False}
    write_json(selection_path, selection)
    return selection


def evaluate_test(manifest_csv: str | Path, image_root: str | Path,
                  output_dir: str | Path, checkpoint_dir: str | Path | None = None,
                  *, device: str = "auto", batch_size: int = 32,
                  num_workers: int = 0) -> dict:
    """Evaluate the frozen models once; subsequent calls verify/reuse results."""
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else output_dir / "checkpoints"
    protocol = json.loads((output_dir / "protocol.json").read_text())
    selection = json.loads((output_dir / "selection.json").read_text())
    if protocol["implementation"] != implementation_provenance():
        raise ValueError("Training implementation or tensor-library versions changed before test")
    if sha256_file(manifest_csv) != selection["manifest_sha256"] or sha256_file(output_dir / "protocol.json") != selection["protocol_sha256"]:
        raise ValueError("Frozen manifest/protocol changed before test")
    for name in selection["models"]:
        if sha256_file(checkpoint_dir / f"{name}.pt") != selection["models"][name]["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {name}")
    final_path = output_dir / "test_summary.json"
    if final_path.exists():
        final = json.loads(final_path.read_text())
        if final["selection_sha256"] != sha256_file(output_dir / "selection.json"):
            raise ValueError("Selection changed after final testing")
        return final
    records, class_names = read_manifest(manifest_csv)
    test_rows = _subset(records, "test", protocol["mode"])
    train_rows = _subset(records, "train", protocol["mode"])
    majority = int(np.bincount([r["class_id"] for r in train_rows], minlength=len(class_names)).argmax())
    majority_dir = output_dir / "majority"
    majority_dir.mkdir(exist_ok=True)
    # Finite one-hot log probabilities give confidence 1 for the hard majority rule.
    logits = np.full((len(test_rows), len(class_names)), -1000.0, dtype=np.float32)
    logits[:, majority] = 0.0
    results = {"majority": _export_predictions(majority_dir, "test", test_rows, logits, class_names)}
    target = choose_device(device)
    loader = _loader(ImageDataset(test_rows, image_root, protocol["image_size"]), batch_size,
                     num_workers=num_workers)
    for config in protocol["configurations"]:
        name = config["name"]
        checkpoint = torch.load(checkpoint_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        model = PlantClassifier(len(class_names), config["fine_tune"], pretrained=False).to(target)
        model.load_state_dict(checkpoint["state_dict"])
        _, logits = _predict(model, loader, target)
        results[name] = _export_predictions(output_dir / name, "test", test_rows, logits, class_names)
        print(f"Frozen test {name}: macro-F1 {results[name]['macro_f1']:.4f}", flush=True)
        del model
    final = {"selected_model": selection["selected_model"], "mode": protocol["mode"],
             "selection_sha256": sha256_file(output_dir / "selection.json"),
             "manifest_sha256": selection["manifest_sha256"], "n_test": len(test_rows),
             "class_names": class_names, "models": results,
             "test_policy": "All configurations frozen before first test evaluation; no test-driven tuning"}
    write_json(final_path, final)
    return final
